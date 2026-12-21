"""Occupancy analysis with legacy tabular endpoint output."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace


def count_defects(frame, data):
    """Historical OVITO callback. Timestep stores a zero-based frame index."""
    vacancy = data.attributes["WignerSeitz.vacancy_count"]
    interstitial = data.attributes["WignerSeitz.interstitial_count"]
    if vacancy != interstitial:
        print(f"Warning: Timestep {frame}: Vacancies({vacancy}) != Interstitials({interstitial})",
              flush=True)
    data.attributes.update(Frenkel_pairs=interstitial, Timestep=frame)


def _legacy_endpoint(trajectory):
    """Support dump-only archives, without generating scientific occupancy evidence."""
    try:
        from ovito.io import import_file
        from ovito.modifiers import WignerSeitzAnalysisModifier
    except ImportError as error:
        raise RuntimeError("Install OVITO in the analysis Python environment") from error
    pipeline = import_file(str(trajectory))
    if pipeline.source.num_frames < 2:
        raise ValueError(f"Expected a reference and final trajectory frame: {trajectory}")
    pipeline.modifiers.append(WignerSeitzAnalysisModifier(reference_frame=0))
    pipeline.modifiers.append(count_defects)
    frame = pipeline.source.num_frames - 1
    data = pipeline.compute(frame)
    count = data.attributes["Frenkel_pairs"]
    if data.attributes["WignerSeitz.vacancy_count"] != count:
        raise ValueError("Expected balanced vacancy and interstitial counts")
    return SimpleNamespace(frame=frame, excess_atom_count=count)


def write_legacy_summary(work_dir, endpoint, energy, output_dir=None):
    summary = f"{endpoint.frame}\t{endpoint.excess_atom_count}\n"
    contents = "Timestep\tFrenkel_pairs\n" + summary
    if output_dir is not None:
        (Path(output_dir) / "final_defect_summary.txt").write_text(contents, encoding="utf-8")
    (Path(work_dir) / "final_defect_summary.txt").write_text(contents, encoding="utf-8")
    history = Path(work_dir) / "defect_evolution_history.txt"
    header = not history.exists() or history.stat().st_size == 0
    with history.open("a", encoding="utf-8") as stream:
        if header:
            stream.write("Energy(eV)\tTimestep\tFrenkel_pairs\n")
        stream.write(f"{energy:.4f}\t{summary}" if energy is not None else f"NaN\t{summary}")


def analyze_cascade(work_dir, cascade_dir, energy, output_dir=None, *, trajectory=None,
                    reference=None, cluster_cutoff=None, describe_clusters=False,
                    occupancy_only=False):
    if occupancy_only and (trajectory is None or reference is None):
        raise ValueError("Occupancy evidence requires explicit trajectory and reference paths")
    case = Path(cascade_dir)
    explicit = (trajectory is not None or reference is not None or cluster_cutoff is not None
                or describe_clusters)
    trajectory = Path(trajectory) if trajectory else case / "dump.xyz"
    reference = Path(reference) if reference else case / "model.xyz"
    if not explicit and not reference.exists():
        write_legacy_summary(work_dir, _legacy_endpoint(trajectory), energy, output_dir)
        return
    if __package__:
        from ._analysis import analyze_occupancy, write_occupancy
    else:
        # Use only the helpers alongside this file. The external interpreter
        # needs NumPy and OVITO, without TDEkit or ASE installed.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from _analysis import analyze_occupancy, write_occupancy
    if explicit:
        frames = write_occupancy(Path(output_dir or work_dir), trajectory, reference,
                                 cluster_cutoff, describe_clusters)
    else:
        # Historical endpoint calls can share a work directory across cases.
        frames = tuple(analyze_occupancy(trajectory, reference=reference))
    if len(frames) < 2 or frames[-1].vacancy_count != frames[-1].excess_atom_count:
        raise ValueError("Expected a complete trajectory with balanced defect counts")
    if not occupancy_only:
        write_legacy_summary(work_dir, frames[-1], energy, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", required=True)
    parser.add_argument("--cascade_dir", required=True)
    parser.add_argument("--energy", type=float)
    parser.add_argument("--output_dir")
    parser.add_argument("--occupancy-only", action="store_true")
    parser.add_argument("--trajectory")
    parser.add_argument("--reference")
    parser.add_argument("--cluster-cutoff", type=float)
    parser.add_argument("--describe-clusters", action="store_true")
    analyze_cascade(**vars(parser.parse_args()))
