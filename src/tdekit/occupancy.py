"""Frame-resolved Wigner–Seitz occupancy using the optional OVITO backend."""

import gzip
import shutil
import tempfile
from contextlib import contextmanager
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np


@dataclass(frozen=True)
class SiteOccupancy:
    site_index: int
    site_id: Optional[int]
    reference_species: str
    species_counts: dict[str, int]
    atom_ids: Optional[tuple[int, ...]]
    kind: str


@dataclass(frozen=True)
class ClusterGeometry:
    periodic_axes: tuple[bool, bool, bool]
    radius_of_gyration_angstrom: Optional[float]
    principal_axis: Optional[tuple[float, float, float]]
    relative_shape_anisotropy: Optional[float]


@dataclass(frozen=True)
class DefectSiteCluster:
    kind: str
    site_indices: tuple[int, ...]
    geometry: Optional[ClusterGeometry] = None


@dataclass(frozen=True)
class OccupancyFrame:
    frame: int
    time_fs: Optional[float]
    vacancy_count: int
    overoccupied_site_count: int
    excess_atom_count: int
    antisite_count: int
    sites: tuple[SiteOccupancy, ...]
    clusters: Optional[tuple[DefectSiteCluster, ...]] = None

    def cluster_size_histogram(self) -> Optional[dict[str, dict[int, int]]]:
        if self.clusters is None:
            return None
        counts = {}
        for cluster in self.clusters:
            counts.setdefault(cluster.kind, Counter())[len(cluster.site_indices)] += 1
        return {kind: dict(histogram) for kind, histogram in counts.items()}


def _species(particles):
    prop = particles["Particle Type"]
    names = {kind.id: kind.name or str(kind.id) for kind in prop.types}
    return np.asarray([names[int(value)] for value in prop])


def _identifiers(particles):
    if "Particle Identifier" not in particles:
        return None
    ids = np.asarray(particles["Particle Identifier"])
    if np.unique(ids).size != ids.size:
        raise ValueError("Particle identifiers must be unique within a frame")
    return ids


def _cluster_geometry(group, finder, data):
    images = {group[0]: np.zeros(3, dtype=int)}
    pending = deque([group[0]])
    members = set(group)
    periodic_axes = np.zeros(3, dtype=bool)
    while pending:
        site = pending.popleft()
        for neighbor in finder.find(site):
            if neighbor.index not in members:
                continue
            image = images[site] + neighbor.pbc_shift
            if neighbor.index in images:
                periodic_axes |= image != images[neighbor.index]
            else:
                images[neighbor.index] = image
                pending.append(neighbor.index)

    flags = tuple(map(bool, periodic_axes))
    if periodic_axes.any():
        return ClusterGeometry(flags, None, None, None)
    if len(images) != len(group):
        raise RuntimeError("Cannot unwrap a disconnected cluster")
    shifts = np.array([images[site] for site in group])
    positions = np.asarray(data.particles.positions)[group] + shifts @ np.asarray(data.cell)[:, :3].T
    centered = positions - positions.mean(axis=0)
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(group))
    eigenvalues = eigenvalues.clip(min=0)
    total = eigenvalues.sum()
    if total == 0:
        return ClusterGeometry(flags, 0.0, None, None)
    axis = None
    if not np.isclose(eigenvalues[-1], eigenvalues[-2], rtol=1e-8, atol=0):
        principal = axes[:, -1]
        principal *= np.sign(principal[np.argmax(abs(principal))])
        axis = tuple(map(float, principal))
    anisotropy = 1.5 * np.sum((eigenvalues / total)**2) - 0.5
    return ClusterGeometry(flags, float(np.sqrt(total)), axis, float(np.clip(anisotropy, 0, 1)))


def _cluster_sites(sites, reference, cutoff, describe):
    from ovito.data import CutoffNeighborFinder, DataCollection
    from ovito.modifiers import ClusterAnalysisModifier

    by_kind = {}
    for site in sites:
        by_kind.setdefault(site.kind, []).append(site.site_index)
    clusters = []
    for kind, indices in by_kind.items():
        data = DataCollection()
        data.create_cell(np.asarray(reference.cell), pbc=reference.cell.pbc)
        data.create_particles().create_property(
            "Position", data=np.asarray(reference.particles.positions)[indices]
        )
        data.apply(ClusterAnalysisModifier(cutoff=cutoff))
        groups = {}
        for local_index, label in enumerate(data.particles["Cluster"]):
            groups.setdefault(int(label), []).append(local_index)
        finder = CutoffNeighborFinder(cutoff, data) if describe else None
        for group in groups.values():
            geometry = _cluster_geometry(group, finder, data) if finder is not None else None
            clusters.append(DefectSiteCluster(kind, tuple(indices[i] for i in group), geometry))
    return tuple(clusters)


def _gzip_input(path):
    with Path(path).open("rb") as stream:
        return stream.read(2) == b"\x1f\x8b"


@contextmanager
def _ovito_source(path):
    # OVITO 3.17 selects gzip by suffix. Keep the original untouched and
    # copy compressed bytes only if the extension disagrees with the magic.
    path = Path(path)
    compressed = _gzip_input(path)
    if compressed == (path.suffix == ".gz"):
        yield path
    else:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / ("trajectory.gz" if compressed else "trajectory")
            shutil.copyfile(path, copy)
            yield copy


def _clock_scale(path, time_unit):
    # OVITO exposes ITEM: TIME in native units. A LAMMPS step number has
    # no time unit and must never stand in for the physical clock.
    opener = gzip.open if _gzip_input(path) else open
    with opener(path, "rb") as stream:
        header = stream.readline(256).strip()
        unit = stream.readline(256).strip() if header == b"ITEM: UNITS" else None
    expected = {b"metal": "ps", b"real": "fs"}.get(unit)
    if unit is not None and expected is None:
        raise ValueError("Unsupported LAMMPS dump unit style")
    if expected and time_unit and time_unit != expected:
        raise ValueError("Time unit conflicts with the LAMMPS dump header")
    if time_unit is None:
        if header.startswith(b"ITEM:") and expected is None:
            raise ValueError("LAMMPS dump requires a known time unit")
        time_unit = expected or "fs"
    if time_unit not in {"ps", "fs"}:
        raise ValueError("Expected time_unit fs or ps")
    return 1000.0 if time_unit == "ps" else 1.0


def _trajectory_species(particles, site_species, type_map):
    species = _species(particles)
    numeric = all(label.isdecimal() for label in set(species))
    if type_map is None:
        if numeric != all(label.isdecimal() for label in set(site_species)):
            raise ValueError("Numeric and named species require an explicit type_map")
        return species
    if (not numeric or not isinstance(type_map, (list, tuple))
            or any(not isinstance(name, str) or not name for name in type_map)
            or len(set(type_map)) != len(type_map) or set(type_map) != set(site_species)):
        raise ValueError("Expected a complete type_map in LAMMPS type order")
    ids = species.astype(int)
    if np.any(ids < 1) or np.any(ids > len(type_map)):
        raise ValueError("Trajectory type outside type_map")
    return np.asarray(type_map)[ids - 1]


def analyze_occupancy(trajectory, *, reference, map_to_reference=False,
                      cluster_cutoff_angstrom=None, describe_clusters=False,
                      time_unit=None, type_map=None) -> Iterator[OccupancyFrame]:
    """Yield one occupancy summary per frame using a single reference structure.

    Antisites are singly occupied sites with a species mismatch. Reported
    identifiers come from the inputs. The reader does not synthesize IDs.
    GPUMD Time is in fs. LAMMPS metal uses ps and real uses fs (also for gzip).
    Supply type_map in type-ID order for numeric particle types and a named reference.
    Optional clustering uses reference-site distances within each defect kind.
    """
    with _ovito_source(trajectory) as source:
        yield from _occupancy_frames(source, reference, map_to_reference, cluster_cutoff_angstrom,
                                     describe_clusters, time_unit, type_map)


def _occupancy_frames(trajectory, reference, map_to_reference, cluster_cutoff_angstrom,
                      describe_clusters, time_unit, type_map):
    try:
        from ovito.io import import_file
        from ovito.modifiers import WignerSeitzAnalysisModifier
        from ovito.pipeline import FileSource, ReferenceConfigurationModifier
    except ImportError as error:
        raise RuntimeError("Install TDEkit with the analysis extra to use OVITO") from error

    if describe_clusters and cluster_cutoff_angstrom is None:
        raise ValueError("Cluster geometry requires a cluster cutoff")
    if cluster_cutoff_angstrom is not None:
        if not np.isfinite(cluster_cutoff_angstrom) or cluster_cutoff_angstrom <= 0:
            raise ValueError("Expected a positive finite cluster cutoff in Å")

    scale = _clock_scale(trajectory, time_unit)
    pipeline = import_file(str(Path(trajectory)))
    modifier = WignerSeitzAnalysisModifier(output_displaced=True)
    modifier.reference = FileSource()
    modifier.reference.load(str(Path(reference)))
    if modifier.reference.num_frames != 1:
        raise ValueError("Expected exactly one frame in the reference file")
    ref = modifier.reference.compute(0)
    site_species = _species(ref.particles)
    site_ids = _identifiers(ref.particles)
    if map_to_reference:
        if not all(ref.cell.pbc):
            raise ValueError("Affine mapping requires a fully periodic reference")
        modifier.affine_mapping = ReferenceConfigurationModifier.AffineMapping.ToReference
    pipeline.modifiers.append(modifier)

    for frame in range(pipeline.source.num_frames):
        if map_to_reference and not all(pipeline.source.compute(frame).cell.pbc):
            raise ValueError("Affine mapping requires fully periodic trajectory frames")
        data = pipeline.compute(frame)
        particles = data.particles
        indices = np.asarray(particles["Site Index"])
        species = _trajectory_species(particles, site_species, type_map)
        ids = _identifiers(particles)
        counts = np.bincount(indices, minlength=len(site_species))
        antisite = np.zeros(len(counts), dtype=bool)
        single_mismatch = (counts[indices] == 1) & (species != site_species[indices])
        antisite[indices[single_mismatch]] = True
        order = np.argsort(indices, kind="stable")
        offsets = np.concatenate(([0], np.cumsum(counts)))
        sites = []
        for site in np.flatnonzero((counts != 1) | antisite):
            occupants = order[offsets[site]:offsets[site + 1]]
            kind = "vacancy" if counts[site] == 0 else "antisite" if antisite[site] else "overoccupied"
            sites.append(SiteOccupancy(
                int(site), None if site_ids is None else int(site_ids[site]),
                str(site_species[site]), dict(Counter(map(str, species[occupants]))),
                None if ids is None else tuple(map(int, ids[occupants])), kind,
            ))
        clusters = None if cluster_cutoff_angstrom is None else _cluster_sites(
            sites, ref, cluster_cutoff_angstrom, describe_clusters
        )
        time = data.attributes.get("Time")
        if time is not None and not np.isfinite(float(time) * scale):
            raise ValueError("Nonfinite trajectory time")
        yield OccupancyFrame(
            frame, None if time is None else float(time) * scale,
            int(np.count_nonzero(counts == 0)), int(np.count_nonzero(counts > 1)),
            int(np.maximum(counts - 1, 0).sum()), int(antisite.sum()), tuple(sites), clusters,
        )
