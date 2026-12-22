"""Run one bounded TDE job, resuming only complete independently verified cases."""

import argparse
import json
import os
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ._analysis import frame_from_dict
from ._execution import regular_file
from ._files import atomic_json, encode, fingerprint, input_file, read_json, sha256
from ._job import prepare_job
from ._results import summarize_job
from .recoil import RecoilEvent
from .tde import TDESearch


@contextmanager
def _exclusive_directory(path):
    import fcntl

    if path.is_symlink():
        raise ValueError("The work directory cannot be a symlink")
    path.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("TDE job directory already in use") from error
        yield path.resolve()
    finally:
        os.close(fd)


def _mkdir(root, name):
    target = root / name
    if target.is_symlink():
        raise ValueError("Unexpected symlink in work directory")
    target.mkdir(exist_ok=True)
    return target


def _bind(root, job, validation):
    manifest = root / "job_manifest.json"
    data = {"schema_version": 1, "kind": "tde_job_manifest", "input_sha256": job.input_sha256,
            "config": job.config, "sources": job.sources, "commands": job.backend.commands,
            "validation": validation}
    if manifest.exists() or manifest.is_symlink():
        if encode(read_json(manifest)) != encode(data):
            raise ValueError("Job inputs changed. Preserve this work directory and use a new one")
    elif any(not path.name.startswith(".pending-") for path in root.iterdir()):
        raise ValueError("Refusing to reuse a directory without a valid job manifest")
    else:
        atomic_json(manifest, data)
    return _mkdir(root, "cases")


def _identity(job, trial):
    data = {**trial.key, "job_sha256": job.input_sha256, "thermal_sha256": trial.thermal_sha256,
            "source_sha256": trial.sha256}
    return {**data, "input_sha256": fingerprint(data)}


def _evidence(job, case, trial, direction):
    """The success marker binds generated inputs, logs and raw + normalized frames."""
    native = (["model.xyz", "run.in", "dump.xyz", "gpumd.out"] if job.backend.name == "gpumd"
              else ["model.data", "in.lammps", "trajectory.dump", "lammps.out"])
    required = [*native, *job.staged, "recoil.json", "reference.xyz", "occupancy.xyz",
                "occupancy.json"]
    files = {name: sha256(input_file(case, name)) for name in required}
    if any(files[name] != expected for name, expected in job.staged.items()):
        raise ValueError("Staged file digest mismatch")
    receipt = read_json(case / "recoil.json")
    times = receipt["sample_times_fs"]
    if (receipt["kind"] != "recoil" or receipt["status"] != "validated"
            or receipt["engine"] != job.backend.name or receipt["atom_identity"] != job.backend.identity
            or receipt["mode"] != job.config["recoil_mode"]
            or receipt["requested_energy_ev"] != trial.energy_eV
            or receipt["natoms"] != len(job.structure)
            or receipt["atom_id"] != direction["pka"]["atom_id"]
            or receipt["element"] != direction["pka"]["element"]
            or not np.allclose(receipt["direction_cartesian"], direction["direction"]["cartesian_unit"],
                               rtol=0, atol=1e-12)
            or len(times) != len(job.times_fs)
            or not np.allclose(times, job.times_fs, rtol=0, atol=1e-5)):
        raise ValueError("Recoil evidence does not match the requested event")
    occupancy = read_json(case / "occupancy.json")
    frames = occupancy["frames"]
    if (occupancy["kind"] != "occupancy" or len(frames) != len(times)
            or any(frame["frame"] != i or frame["time_fs"] is None
                   or abs(frame["time_fs"] - times[i]) > 1e-5
                   or frame["clusters"] is None or frame["vacancy_count"] < 0
                   or frame["vacancy_count"] != frame["excess_atom_count"]
                   for i, frame in enumerate(frames))):
        raise ValueError("Invalid occupancy evidence")
    endpoint = frame_from_dict(frames[-1])
    return files, endpoint, receipt


def _completion(identity, files):
    return {"schema_version": 1, "kind": "tde_completion", "status": "complete",
            **identity, "files": files, "result_sha256": fingerprint(files)}


def _entry(root, marker, record, receipt):
    return {**{key: value for key, value in record.items() if key != "files"},
            "path": marker.relative_to(root).as_posix(), "sha256": sha256(marker),
            "velocity_increment_energy_eV": receipt["velocity_increment_energy_ev"],
            "kinetic_energy_change_eV": receipt["kinetic_energy_change_ev"],
            "pka_kinetic_energy_change_eV": receipt["pka_kinetic_energy_change_ev"],
            "final_pka_energy_eV": receipt["final_pka_energy_ev"],
            "sample_times_fs": receipt["sample_times_fs"]}


def _recover(root, folder, job, trial, direction, identity):
    for case in sorted(folder.iterdir()):
        if (case.is_symlink() or not case.is_dir()
                or not re.fullmatch("attempt-[0-9a-f]{32}", case.name)):
            continue
        for marker in case.glob("complete-*.json"):
            try:
                record = read_json(marker)
                if marker.name != f"complete-{fingerprint(record)}.json":
                    continue
                if any(record.get(key) != value for key, value in identity.items()):
                    continue
                files, endpoint, receipt = _evidence(job, case, trial, direction)
                if encode(record) != encode(_completion(identity, files)):
                    continue
                return endpoint, _entry(root, marker, record, receipt)
            except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError):
                # Evidence is immutable. Preserve the previous attempt for diagnosis.
                continue
    return None


def _execute(job, trial, direction, case):
    search = TDESearch(case.parent, backend=job.backend)
    event = RecoilEvent(direction["pka"]["atom_id"], trial.energy_eV,
                        direction["direction"]["cartesian_unit"], job.config["recoil_mode"])
    search.run_trial(trial.load(job.structure), event, case, reference=job.reference,
                     sample_times_fs=job.times_fs,
                     cluster_cutoff_angstrom=job.config["cluster_cutoff_A"],
                     describe_clusters=True)


def run_job(config_path, work_dir, *, standalone=False, trust_model_sha256=None):
    """Run missing cases serially. Re-running an unchanged job performs no MD."""
    job = prepare_job(config_path, standalone=standalone)
    validation = job.validate(trust_model_sha256=trust_model_sha256)
    with _exclusive_directory(Path(work_dir)) as root:
        cases = _bind(root, job, validation)
        completed, pending = {}, []
        directions = {item["direction_id"]: item for item in job.directions}
        # Discover all valid cases before launching, including any after a damaged record.
        for trial in job.trials:
            folder = _mkdir(cases, fingerprint(trial.key))
            direction = directions[trial.direction_id]
            identity = _identity(job, trial)
            recovered = _recover(root, folder, job, trial, direction, identity)
            if recovered is None:
                pending.append((trial, folder, direction, identity))
            else:
                completed[trial] = recovered

        summary_path = root / "tde_summary.json"

        def report():
            summary = summarize_job(job, completed, validation)
            if summary_path.is_symlink():
                raise ValueError("Unexpected symlink at the job summary")
            if summary_path.exists():
                previous = regular_file(summary_path).read_bytes()
                if previous == encode(summary) + b"\n":
                    return
                # A fully recovered v1 summary may be pinned by an external
                # receipt. Its descriptive assessment is available via API.
                if not pending:
                    # Older v1 writers copied the potential's receipt flag,
                    # both before and after adding the nested assessment.
                    original = {**summary, "exploratory": validation["exploratory"]}
                    if previous == encode(original) + b"\n":
                        return
                    original.pop("credibility")
                    if previous == encode(original) + b"\n":
                        return
            atomic_json(summary_path, summary)

        if pending:
            report()
        try:
            for trial, folder, direction, identity in pending:
                case = folder / f"attempt-{uuid.uuid4().hex}"
                _execute(job, trial, direction, case)
                files, endpoint, receipt = _evidence(job, case, trial, direction)
                record = _completion(identity, files)
                marker = case / f"complete-{fingerprint(record)}.json"
                atomic_json(marker, record)
                completed[trial] = endpoint, _entry(root, marker, record, receipt)
        finally:
            report()
        return read_json(summary_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--work-dir", type=Path)
    mode.add_argument("--inspect", action="store_true",
                      help="Print preflight JSON without running an engine or loading a model")
    parser.add_argument("--standalone", action="store_true",
                        help="Run a trusted local job outside a managed site (exploratory only)")
    parser.add_argument("--trust-model-sha256", metavar="SHA256",
                        help="Independently verified digest of the standalone MACE export")
    args = parser.parse_args(argv)
    try:
        if args.inspect:
            from ._job import inspect_job
            if args.trust_model_sha256 is not None:
                raise ValueError("--trust-model-sha256 applies only to execution")
            print(json.dumps(inspect_job(args.config, standalone=args.standalone), allow_nan=False))
            return 0
        summary = run_job(args.config, args.work_dir, standalone=args.standalone,
                          trust_model_sha256=args.trust_model_sha256)
    except subprocess.CalledProcessError as error:
        print(f"Engine exited with status {error.returncode}. See retained case logs.", file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, OverflowError) as error:
        print(f"TDE job rejected: {error}", file=sys.stderr)
        return 1
    print(f"{summary['n_completed']} complete. Summary at {args.work_dir / 'tde_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
