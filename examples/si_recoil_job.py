"""Generate a Si interface check for GPUMD 5.9.1 or LAMMPS metal.

The two seeded Maxwell states are synthetic controls, not equilibrated MD.
The 1 fs endpoint tests transport of data and units only.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk

from tdekit.core import dump_xyz


def generate(folder, engine, command, potential, *, single=False):
    source = Path(potential)
    if engine == "gpumd":
        with source.open("r", encoding="utf-8") as stream:
            if stream.readline().split() != ["nep4", "1", "Si"]:
                raise ValueError("Supply a single-element Si NEP4 file")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    filename = "nep.txt" if engine == "gpumd" else "Si.sw"
    staged = folder / filename
    shutil.copyfile(source, staged)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
    for label in ("structure", "reference"):
        with (folder / f"{label}.xyz").open("x", encoding="utf-8") as stream:
            dump_xyz(stream, atoms)

    pools = {"search": [], "verify": []}
    for phase, seed in (("search", 7411), ("verify", 8111)):
        if single and phase == "verify":
            break
        state = atoms.copy()
        masses = state.get_masses()[:, None]
        rng = np.random.default_rng(seed)
        velocities = rng.normal(size=(len(state), 3)) * np.sqrt(units.kB * 300 / masses)
        velocities -= np.average(velocities, axis=0, weights=masses[:, 0])
        state.info["velocities"] = units.fs * velocities
        with (folder / f"{phase}.xyz").open("x", encoding="utf-8") as stream:
            dump_xyz(stream, state)
        pools[phase].append({"repeat_id": f"seed-{seed}", "path": f"{phase}.xyz",
                             "source": f"synthetic Maxwell 300 K seed {seed}, COM removed"})
    job = {
        "schema_version": 1, "kind": "tde_job", "engine": engine,
        "mode": "single_recoil" if single else "single_direction",
        "command": command, "structure": "structure.xyz", "reference": "reference.xyz",
        "potential": {"style": "nep" if engine == "gpumd" else "sw",
                      "path": filename, "sha256": hashlib.sha256(staged.read_bytes()).hexdigest()},
        "sampling": "paired", "thermal_states": pools, "extra_files": {},
        "directions": [{"direction_id": "si-110",
                        "pka": {"atom_id": 1, "element": "Si"},
                        "direction": {"basis": "crystal", "vector": [1, 1, 0]}}],
        "reduce_symmetry": False, "recoil_mode": "impulse",
        "energies_eV": [1.0] if single else [0.0, 1.0], "p_threshold": 0.5,
        "time_step_fs": 0.125, "dump_interval_steps": 4, "steps": 8,
        "cluster_cutoff_A": 3.0,
    }
    path = folder / "job.json"
    path.write_text(json.dumps(job, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=("gpumd", "lammps"), required=True)
    parser.add_argument("--potential", type=Path, required=True, help="NEP4 for Si or Si.sw")
    parser.add_argument("--single", action="store_true", help="Only one 1 eV search event")
    parser.add_argument("--command", nargs=argparse.REMAINDER, required=True,
                        help="Last option. Full engine argv including optional MPI launcher")
    args = parser.parse_args()
    if not args.command:
        parser.error("Supply an engine command")
    print(generate(args.output, args.engine, args.command, args.potential, single=args.single))


if __name__ == "__main__":
    main()
