"""Export selected search frames as unlabelled candidates, without a training dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.io import iread

from ._files import atomic_json, fingerprint, input_file, read_json, sha256


def _geometry(stream, atoms):
    """Write only periodic geometry in Å, with no labels, metadata or velocities."""
    if (not 2 <= len(atoms) <= 4096 or not atoms.pbc.all() or not np.isfinite(atoms.cell.array).all()
            or not np.isfinite(atoms.positions).all() or np.linalg.det(atoms.cell.array) <= 0
            or min(atoms.numbers) <= 0):
        raise ValueError("Expected a finite, periodic, right-handed candidate with 2–4096 atoms")
    # Keep memory linear even for skewed cells or long vacuum regions.
    minimum = min(float(atoms.get_distances(i, range(i + 1, len(atoms)), mic=True).min())
                  for i in range(len(atoms)-1))
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError("Invalid minimum interatomic distance")
    cell = " ".join(f"{v:.17g}" for v in atoms.cell.array.ravel())
    stream.write(f'{len(atoms)}\nLattice="{cell}" Properties=species:S:1:pos:R:3 pbc="T T T"\n')
    for atom in atoms:
        x, y, z = atom.position
        stream.write(f"{atom.symbol} {x:.17g} {y:.17g} {z:.17g}\n")
    return minimum


def export_feedback(work_dir, output, *, case_sha256, seed, selections):
    """Package one search trajectory for manual review, never verification frames.

    Select a summary record by its completion file SHA-256. Supply the actual
    thermal seed and an index -> (reason, force uncertainty in eV/Å or None)
    mapping. Neither these annotations nor the local hashes confer approval.
    """
    root = Path(work_dir)
    summary = read_json(input_file(root, "tde_summary.json"))
    if (summary["kind"] != "tde_summary" or summary["schema_version"] != 1
            or type(seed) is not int or seed < 0 or not selections
            or any(type(i) is not int or i < 0 for i in selections)):
        raise ValueError("Expected v1 summary, thermal seed and nonnegative frame indices")
    matches = [r for r in summary["records"] if r["sha256"] == case_sha256]
    if len(matches) != 1 or matches[0]["stage"] != "search":
        raise ValueError("Select exactly one completed search record")
    row = matches[0]
    marker = input_file(root, row["path"])
    record = read_json(marker, expected_sha256=case_sha256)
    if (record["kind"] != "tde_completion" or record["status"] != "complete"
            or record["stage"] != "search" or record["job_sha256"] != summary["input_sha256"]
            or fingerprint(record["files"]) != record["result_sha256"]):
        raise ValueError("Inconsistent search completion record")
    manifest = read_json(input_file(root, "job_manifest.json"))
    potential = manifest["sources"]["potential"]["sha256"]
    if (manifest["input_sha256"] != record["job_sha256"]
            or potential != summary["sources"]["potential"]["sha256"]
            or potential != manifest["config"]["potential"]["sha256"]):
        raise ValueError("Potential or job binding differs from the summary")
    source = input_file(marker.parent, "occupancy.xyz")
    digest = record["files"]["occupancy.xyz"]
    receipt = read_json(input_file(marker.parent, "recoil.json"),
                        expected_sha256=record["files"]["recoil.json"])
    times = receipt["sample_times_fs"]
    direction = receipt["direction_cartesian"]
    if (len(direction) != 3 or not np.isclose(np.linalg.norm(direction), 1, atol=1e-8, rtol=0)
            or any(t < 0 for t in times) or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("Expected a unit direction and strictly increasing nonnegative times")
    if (sha256(source) != digest or max(selections) >= len(times)
            or record["energy_eV"] != receipt["requested_energy_ev"]):
        raise ValueError("Trajectory, frame or energy differs from the search record")

    output = Path(output)
    if output.is_symlink() or output.exists():
        raise ValueError("Choose a new feedback directory")
    frames = []
    species = None
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "feedback"
        folder.mkdir(mode=0o700)
        dataset = folder / "candidates.extxyz"
        with dataset.open("x", encoding="utf-8") as stream:
            for index, atoms in enumerate(iread(str(source), format="extxyz", index=":")):
                if index not in selections:
                    continue
                if species is None:
                    species = atoms.numbers
                if not np.array_equal(species, atoms.numbers):
                    raise ValueError("Selected frames differ in atom types or order")
                reason, uncertainty = selections[index]
                if (reason not in ("high_energy", "short_range", "uncertain")
                        or (reason == "uncertain" and uncertainty is None)
                        or (uncertainty is not None and
                            (type(uncertainty) not in (int, float)
                             or not np.isfinite(uncertainty) or uncertainty < 0))):
                    raise ValueError("Invalid candidate reason or uncertainty")
                if not np.isclose(atoms.info["Time"], times[index], atol=1e-5, rtol=0):
                    raise ValueError("Candidate time differs from recoil receipt")
                frames.append(dict(
                    frame_index=len(frames), source_frame=index, trajectory_sha256=digest,
                    run_sha256=record["job_sha256"], seed=seed, time_fs=times[index],
                    potential_sha256=potential,
                    energy_eV=record["energy_eV"], direction=direction,
                    reason=reason, uncertainty_eV_A=uncertainty, min_distance_A=_geometry(stream, atoms),
                ))
        if len(frames) != len(selections) or sha256(source) != digest:
            raise ValueError("Missing or changed candidate frames")
        data = dict(schema_version=1, kind="recoil_candidates", split="candidate",
                    dataset_sha256=sha256(dataset), frames=frames)
        atomic_json(folder / "feedback.json", data)
        if dataset.stat().st_size > 64 * 1024**2 or (folder / "feedback.json").stat().st_size > 4 * 1024**2:
            raise ValueError("Select fewer frames for this review bundle")
        folder.rename(output)
    return data
