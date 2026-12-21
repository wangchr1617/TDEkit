"""Bridge accepted recoil frames and the independent Wigner–Seitz reference."""

import json
import subprocess
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path

import numpy as np

if __package__:
    from .occupancy import (ClusterGeometry, DefectSiteCluster, OccupancyFrame, SiteOccupancy,
                            analyze_occupancy)
else:
    # Executed by defects_analyzer.py in a separate OVITO-only environment.
    from occupancy import (ClusterGeometry, DefectSiteCluster, OccupancyFrame, SiteOccupancy,
                           analyze_occupancy)


def _write_xyz(stream, atoms, ids, time_fs=None):
    # Preserve the original ASE basis and the species attached to each ID.
    # The raw LAMMPS dump instead uses restricted-triclinic axes and numeric types.
    cell = " ".join(f"{x:.17g}" for x in atoms.cell.array.ravel())
    flags = " ".join("T" if flag else "F" for flag in atoms.pbc)
    time = "" if time_fs is None else f"Time={time_fs:.17g} "
    stream.write(f'{len(atoms)}\n{time}Lattice="{cell}" pbc="{flags}" '
                 'Properties=species:S:1:pos:R:3:id:I:1\n')
    for atom, atom_id in zip(atoms, ids):
        x, y, z = atom.position
        stream.write(f"{atom.symbol} {x:.17g} {y:.17g} {z:.17g} {atom_id}\n")


def frame_from_dict(data):
    sites = tuple(SiteOccupancy(**{**site, "atom_ids": None if site["atom_ids"] is None
                                   else tuple(site["atom_ids"])}) for site in data["sites"])
    clusters = None
    if data["clusters"] is not None:
        clusters = []
        for cluster in data["clusters"]:
            geometry = cluster["geometry"]
            if geometry is not None:
                geometry = ClusterGeometry(tuple(geometry["periodic_axes"]),
                                           geometry["radius_of_gyration_angstrom"],
                                           None if geometry["principal_axis"] is None
                                           else tuple(geometry["principal_axis"]),
                                           geometry["relative_shape_anisotropy"])
            clusters.append(DefectSiteCluster(cluster["kind"], tuple(cluster["site_indices"]),
                                              geometry))
        clusters = tuple(clusters)
    return OccupancyFrame(**{**data, "sites": sites, "clusters": clusters})


def _describe_frame(frame):
    data = asdict(frame)
    for cluster in data["clusters"] or ():
        geometry = cluster["geometry"]
        if geometry is None:
            cluster["geometry_reason"] = "not_requested"
            continue
        winding = any(geometry["periodic_axes"])
        if geometry["radius_of_gyration_angstrom"] is None:
            geometry["radius_of_gyration_angstrom_reason"] = "periodic_winding"
        if geometry["principal_axis"] is None:
            geometry["principal_axis_reason"] = "periodic_winding" if winding else "degenerate_axis"
        if geometry["relative_shape_anisotropy"] is None:
            geometry["relative_shape_anisotropy_reason"] = ("periodic_winding" if winding
                                                              else "zero_radius")
    return data


def write_occupancy(directory, trajectory, reference, cutoff, describe):
    frames = tuple(analyze_occupancy(trajectory, reference=reference,
                                     cluster_cutoff_angstrom=cutoff, describe_clusters=describe))
    if not frames:
        raise ValueError("Expected at least one occupancy frame")
    evidence = {"schema_version": 1, "kind": "occupancy",
                "frames": [_describe_frame(frame) for frame in frames]}
    with (directory / "occupancy.json").open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, allow_nan=False)
        stream.write("\n")
    return frames


def analyze_recoil(result, reference, *, cluster_cutoff_angstrom=None,
                   describe_clusters=False, ovito_command=None):
    """Analyze an accepted fixed-cell result using its physical clock and IDs."""
    directory = result.directory
    ref = directory / "reference.xyz"
    trajectory = directory / "occupancy.xyz"
    initial = result.frames[0].atoms
    if (not np.array_equal(reference.numbers, initial.numbers)
            or not np.array_equal(reference.pbc, initial.pbc)
            or not np.allclose(reference.cell, initial.cell, rtol=0, atol=2e-6)):
        raise ValueError("Occupancy reference differs from the recoil basis or species")
    with ref.open("x", encoding="utf-8") as stream:
        _write_xyz(stream, reference, np.arange(1, len(reference) + 1))
    with trajectory.open("x", encoding="utf-8") as stream:
        for frame in result.frames:
            if not np.allclose(reference.cell, frame.atoms.cell, rtol=0, atol=2e-6):
                raise ValueError("TDE requires a fixed cell aligned to the occupancy reference")
            _write_xyz(stream, frame.atoms, frame.atom_ids, frame.time_fs)
    if ovito_command is None:
        frames = write_occupancy(directory, trajectory, ref, cluster_cutoff_angstrom,
                                 describe_clusters)
    else:
        command = [*ovito_command, str(Path(__file__).resolve().with_name("defects_analyzer.py")),
                   "--occupancy-only",
                   "--work_dir", str(directory), "--cascade_dir", str(directory),
                   "--trajectory", str(trajectory), "--reference", str(ref)]
        if cluster_cutoff_angstrom is not None:
            command.extend(["--cluster-cutoff", str(cluster_cutoff_angstrom)])
        if describe_clusters:
            command.append("--describe-clusters")
        subprocess.run(command, check=True, shell=False)
        data = json.loads((directory / "occupancy.json").read_text(encoding="utf-8"))
        frames = tuple(frame_from_dict(record) for record in data["frames"])

    for i, (frame, recoil) in enumerate(zip_longest(frames, result.frames)):
        if (frame is None or recoil is None or frame.frame != i or frame.time_fs is None
                or not np.isclose(frame.time_fs, recoil.time_fs, rtol=0, atol=1e-5)
                or frame.vacancy_count != frame.excess_atom_count):
            raise ValueError("Occupancy clock, frame count or atom balance differs from recoil")
    return frames
