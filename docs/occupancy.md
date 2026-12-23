# Frame-resolved lattice occupancy

Install the optional OVITO backend with `pip install "tdekit[analysis]"` (or `pip install ".[analysis]"` in a source checkout):

```python
from tdekit.occupancy import analyze_occupancy

for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               map_to_reference=True):
    print(frame.time_fs, frame.vacancy_count, frame.excess_atom_count,
          frame.antisite_count)
```

Supply a single-frame `reference.xyz` with the ideal lattice site species. For fully periodic cells, `map_to_reference=True` removes homogeneous affine cell deformation before assigning atoms to sites. Keep species names (or numeric type IDs) consistent between trajectory and reference; when matching numeric LAMMPS types to a named reference, pass `type_map=["Ge", "Te"]` in type order.

The reader normalizes time units automatically (`fs` for GPUMD `Time` and LAMMPS `real`, `ps` converted to `fs` for LAMMPS `metal`, or pass `time_unit` explicitly if the header is missing). Gzip streams are detected by magic bytes even if the file extension disagrees. Note that raw dumps and their reference must share the same Cartesian basis (the [job CLI](tde-job.md) handles restoring the ASE basis, species, clock, and atom IDs automatically).

Each frame distinguishes vacant sites, overoccupied sites, excess atoms, and singly occupied antisites relative to the reference. Keep in mind that vacancy and excess-atom counts alone do not pair specific atoms with specific vacancies into physical Frenkel pairs. See the [OVITO Wigner–Seitz analysis documentation](https://ovito.org/docs/current/reference/pipelines/modifiers/wigner_seitz_analysis.html).

## Defect-site clusters

Set a positive `cluster_cutoff_angstrom` to group vacancies, overoccupied sites, and antisites separately via OVITO distance clustering (using the reference cell and periodic boundaries). Cluster size counts reference sites, including isolated single-site clusters, and member indices match `site_index` in the same frame:

```python
for frame in analyze_occupancy("dump.xyz", reference="reference.xyz",
                               cluster_cutoff_angstrom=3.0):
    print(frame.cluster_size_histogram())
```

An empty histogram means no clusters appeared in that frame. Clustering describes reference-site connectivity only (it does not classify interstitial geometries or track clusters across frames). See the [OVITO cluster analysis documentation](https://www.ovito.org/docs/current/reference/pipelines/modifiers/cluster_analysis.html).

## Comparing runs at a fixed observation time

Pass one endpoint per independent repeat into `summarize_trials`, keeping the protocol, reference, cluster cutoff, direction label, and energy consistent:

```python
from tdekit.occupancy_summary import OccupancyTrial, summarize_trials

frames = analyze_occupancy("dump.xyz", reference="reference.xyz",
                           cluster_cutoff_angstrom=3.0)
endpoint = next(frame for frame in frames if frame.time_fs == 0.2)
summary, = summarize_trials(
    [OccupancyTrial(1.0, "+x", "seed-01", endpoint),
     OccupancyTrial(1.0, "+x", "seed-02", None)],
    observation_time_fs=0.2,
)
print(summary.n_valid, summary.missing_repeats, summary.vacancies.mean)
```

Represent missing outcomes as `None`: they are excluded from means and sample standard deviations (which require at least two valid repeats), while valid zero counts are included. Duplicate repeat IDs within the same energy/direction group and mismatched observation times are rejected. Pooled cluster histograms sum across all `n_clustered` valid repeats (including runs with zero clusters).

## Damage probability and sampled threshold intervals

`scan_damage_probability` applies the same repeat and observation-time checks with a Boolean damage rule you supply:

```python
from tdekit.occupancy_summary import scan_damage_probability

scans = scan_damage_probability(
    trials,
    observation_time_fs=0.2,
    damaged=lambda frame: frame.vacancy_count > 0 and frame.excess_atom_count > 0,
    threshold_probability=0.5,
)
```

At each sampled energy, it reports positive/valid counts, missing repeat IDs, and a pointwise 95% Wilson interval. Every adjacent sampled energy pair where the observed fraction crosses `threshold_probability` upward is listed as a bracket (include planned energies with missing outcomes explicitly so gaps are never bridged silently). The `observed_decrease` flag notes any drop between successive available estimates in ascending energy order, including across gaps, without claiming statistical significance. Remember that brackets only mark sampled crossings of point estimates, not confidence intervals on a physical TDE.

### Cluster geometry

With a cutoff set, `describe_clusters=True` computes equal-site-weight radius of gyration, principal axis, and relative shape anisotropy after unwrapping each cluster along periodic neighbor links. If a cycle wraps around the box with nonzero translation, `periodic_axes` records the affected directions and geometry descriptors are left unset (finite clusters crossing a boundary without winding are still measured normally). The principal axis is omitted when the top two eigenvalues are degenerate, and a single site has zero radius and undefined anisotropy.

These descriptors summarize reference-site positions only; they do not classify dislocation or interstitial motifs. To try the probability curve on synthetic endpoints, see [Bracket a damage probability crossing](damage_scan.md).
