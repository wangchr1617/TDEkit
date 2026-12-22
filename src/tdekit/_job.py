"""Version-1, fixed-cell single-job protocol for controlled batch runners."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ase import Atoms, units

from ._execution import resolve_command, validate_extra_files
from ._files import fingerprint, input_file, read_json, sha256
from .directions import direction_orbits
from .lammps import _lammps_basis
from .recoil import GPUMDBackend, LAMMPSBackend, RecoilBackend
from ._runtime import (MANAGED_RUNTIME, authorize_standalone, require_standalone,
                       standalone_model_commands)
from .states import match_structure, read_state, thermal_fingerprint, velocities_fs


@dataclass(frozen=True)
class Trial:
    direction_id: str
    energy_eV: float
    repeat_id: str
    stage: str
    source: Path
    sha256: str
    thermal_sha256: str

    @property
    def key(self):
        return {"direction_id": self.direction_id, "energy_eV": self.energy_eV,
                "repeat_id": self.repeat_id, "stage": self.stage}

    def load(self, structure):
        if sha256(self.source) != self.sha256:
            raise ValueError("Thermal input changed during the job")
        state = read_state(self.source, thermal=True)
        match_structure(structure, state)
        if thermal_fingerprint(state) != self.thermal_sha256:
            raise ValueError("Thermal state changed during the job")
        return state


@dataclass(frozen=True)
class Job:
    config: dict
    structure: Atoms
    reference: Atoms
    directions: list
    trials: list
    backend: RecoilBackend
    times_fs: tuple
    sources: dict
    input_sha256: str
    staged: dict
    input_root: Path
    thermal_temperatures_K: dict

    def validate(self, *, trust_model_sha256=None):
        if self.sources.get("runtime") == "standalone":
            return authorize_standalone(self, trust_model_sha256)
        if trust_model_sha256 is not None:
            raise ValueError("--trust-model-sha256 requires standalone mode")
        return MANAGED_RUNTIME.authorize(self)


def _number(value):
    if type(value) not in (int, float) or not np.isfinite(float(value)):
        raise ValueError("Expected a finite number")
    return float(value)


def _energies(values):
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a non-empty energy grid")
    grid = [_number(value) for value in values]
    if min(grid) < 0 or len(set(grid)) != len(grid):
        raise ValueError("Energy grid must be nonnegative and unique")
    return sorted(grid)


def _grid(config):
    required = {"kind", "schema_version", "engine", "mode", "command", "structure", "reference",
                "potential", "sampling", "thermal_states", "directions", "recoil_mode", "energies_eV",
                "p_threshold", "time_step_fs", "dump_interval_steps", "steps", "cluster_cutoff_A"}
    optional = {"extra_files", "reduce_symmetry", "symprec_A", "verify_energies_eV",
                "expand_equivalents"}
    if required - set(config) or set(config) - required - optional:
        raise ValueError(f"Missing fields {sorted(required - set(config))}, "
                         f"unsupported fields {sorted(set(config) - required - optional)}")
    if (type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["kind"] != "tde_job" or config["engine"] not in ("gpumd", "lammps")
            or config["mode"] not in ("single_recoil", "single_direction", "direction_scan")
            or config["recoil_mode"] not in ("impulse", "replace")
            or config["sampling"] not in ("paired", "independent")
            or not isinstance(config["command"], list)
            or not isinstance(config["directions"], list)
            or not 0 < _number(config["p_threshold"]) <= 1
            or _number(config["cluster_cutoff_A"]) <= 0):
        raise ValueError("Invalid TDE job version, protocol or threshold")
    if config["mode"] != "direction_scan" and len(config["directions"]) != 1:
        raise ValueError("This mode requires exactly one direction")
    interval, steps = config["dump_interval_steps"], config["steps"]
    dt = _number(config["time_step_fs"])
    if (type(interval) is not int or type(steps) is not int
            or min(interval, steps, dt) <= 0 or steps % interval or not np.isfinite(steps * dt)):
        raise ValueError("Require positive sampling steps with a sampled final step")
    return tuple(i * dt for i in range(0, steps + 1, interval))


def _source(root, relative):
    path = input_file(root, relative)
    return path, {"path": relative, "sha256": sha256(path)}


def _trials(root, config, structure, directions):
    pools = config["thermal_states"]
    if (not isinstance(pools, dict) or set(pools) != {"search", "verify"}
            or not all(isinstance(pool, list) for pool in pools.values()) or not pools["search"]):
        raise ValueError("Explicit search and verify thermal pools are required")
    if not pools["verify"] and "verify_energies_eV" in config:
        raise ValueError("Verification energies require independent verification states")
    search = _energies(config["energies_eV"])
    verify = _energies(config.get("verify_energies_eV", search)) if pools["verify"] else []
    if config["mode"] == "single_recoil" and (len(search) != 1 or len(pools["search"]) != 1 or verify):
        raise ValueError("single_recoil requires one energy and one search state only")
    if config["mode"] != "single_recoil" and len(search) < 2:
        raise ValueError("A scan requires at least two search energies")
    paired = config["sampling"] == "paired"
    used_states, repeat_stages, sources, trials = set(), {}, {}, []
    temperatures = {}
    for stage, energies in (("search", search), ("verify", verify)):
        groups = {(d["direction_id"], energy): {} for d in directions for energy in energies}
        sources[stage] = []
        temperatures[stage] = []
        for row in pools[stage]:
            keys = {"repeat_id", "path"} if paired else {"repeat_id", "path", "direction_id", "energy_eV"}
            if not isinstance(row, dict) or set(row) - {"source"} != keys:
                raise ValueError("State fields must match the explicit sampling scheme")
            if "source" in row and (not isinstance(row["source"], str) or not row["source"].strip()):
                raise ValueError("Expected a non-empty thermal provenance string")
            repeat = row["repeat_id"]
            if not isinstance(repeat, str) or not repeat.strip():
                raise ValueError("Expected a non-empty repeat_id")
            if repeat_stages.setdefault(repeat, stage) != stage:
                raise ValueError("Search and verify repeat IDs must be disjoint")
            source, meta = _source(root, row["path"])
            state = read_state(source, thermal=True)
            match_structure(structure, state)
            # Fixed-cell NVE integrates every velocity component. Instantaneous
            # 3N kinetic temperature includes drift and precedes the recoil.
            v = velocities_fs(state) / units.fs
            temperature = float(np.sum(state.get_masses()[:, None] * v**2)
                                / (3 * len(state) * units.kB))
            if not np.isfinite(temperature):
                raise ValueError("Invalid thermal temperature")
            temperatures[stage].append(temperature)
            if config["engine"] == "lammps":
                # Record the actual state-level choice, including cells within
                # the structure matching tolerance of the half-box boundary.
                basis = _lammps_basis(state)
                if basis is not None:
                    meta["lammps_basis"] = basis.tolist()
            thermal = thermal_fingerprint(state)
            if thermal in used_states:
                raise ValueError("Expected distinct physical states across search and verify pools")
            used_states.add(thermal)
            sources[stage].append({**row, **meta, "thermal_sha256": thermal,
                                   "atom_identity": state.info["tde_identity"]})
            points = groups if paired else [(row["direction_id"], _number(row["energy_eV"]))]
            for point in points:
                if point not in groups or repeat in groups[point]:
                    raise ValueError("Unknown point or duplicate repeat at one point")
                groups[point][repeat] = Trial(*point, repeat, stage, source, meta["sha256"], thermal)
        for point, records in groups.items():
            if not records:
                raise ValueError(f"No {stage} states supplied for {point}")
            trials.extend(records.values())
    return trials, sources, temperatures


def _backend(root, config, structure, sources, *, standalone):
    command = resolve_command(config["command"])
    if any(arg in {"-i", "-in", "-input"} for arg in command):
        raise ValueError("TDEkit supplies the engine input filename")
    # Bind argv[0] and explicit absolute executables/scripts in MPI prefixes.
    sources["command_files"] = {
        str(i): {"path": arg, "sha256": _program_sha256(Path(arg))}
        for i, arg in enumerate(command) if Path(arg).is_absolute() and Path(arg).is_file()
    }
    spec = config["potential"]
    if not isinstance(spec, dict) or not {"style", "path", "sha256"} <= set(spec):
        raise ValueError("A potential requires style, path and sha256")
    style = spec["style"]
    model = style == MANAGED_RUNTIME.style or (standalone and style == "libtorch")
    keys = {"style", "path", "sha256"} | ({"manifest"} if model else set())
    if set(spec) - {"type_map"} != keys:
        raise ValueError("Unexpected potential fields")
    potential, sources["potential"] = _source(root, spec["path"])
    if sources["potential"]["sha256"] != spec["sha256"]:
        raise ValueError("Potential SHA-256 mismatch")
    types = sorted(set(structure.get_chemical_symbols()))
    if spec.get("type_map", types) != types:
        raise ValueError("Expected alphabetical LAMMPS type_map matching all structure species")
    sources["potential"].update(style=style, type_map=types)
    files, staged = {}, {}
    extras = config.get("extra_files", {})
    if not isinstance(extras, dict):
        raise ValueError("extra_files maps staged names to relative paths")
    sources["extra_files"] = {}
    for dest, source in extras.items():
        files[dest], sources["extra_files"][dest] = _source(root, source)
        staged[dest] = sources["extra_files"][dest]["sha256"]
    validate_extra_files(files)
    dt, step, n = config["time_step_fs"], config["dump_interval_steps"], config["steps"]
    if config["engine"] == "gpumd":
        if style != "nep":
            raise ValueError("GPUMD requires a NEP potential")
        with potential.open("r", encoding="utf-8") as stream:
            header = stream.readline().split()
        if (len(header) < 3 or not re.fullmatch("nep[345](_zbl)?", header[0])
                or int(header[1]) != len(header[2:]) or not set(types) <= set(header[2:])):
            raise ValueError("Incompatible NEP header or elements")
        sources["potential"]["header"] = header
        commands = ["potential nep.txt", "ensemble nve", "time_step 0",
                    "dump_xyz 1 dump.xyz precision double velocity", "run 1", "ensemble nve",
                    f"time_step {dt:.17g}", f"dump_xyz {step} dump.xyz precision double velocity",
                    f"run {n}"]
        staged["nep.txt"] = spec["sha256"]
        return GPUMDBackend(commands, potential, command, files, staged, input_policy="managed"), staged
    before_read = ()
    classical = {"sw", "tersoff"}
    if standalone:
        classical.update({"eam", "eam/alloy", "eam/fs", "adp", "edip", "vashishta", "tersoff/mod"})
    if model:
        handoff = standalone_model_commands if standalone else MANAGED_RUNTIME.model_commands
        name, pair = handoff(root, spec, sources, types, command)
        if style == "libtorch":
            before_read = ("atom_modify map yes", "newton on")
            sources["before_read"] = list(before_read)
    elif style in classical:
        if style == "eam" and len(types) != 1:
            raise ValueError("Single-file eam requires one element. Use eam/alloy or eam/fs.")
        name = "potential." + style.replace("/", "-")
        suffix = "" if style == "eam" else " " + " ".join(types)
        pair = [f"pair_style {style}", f"pair_coeff * * {name}{suffix}"]
    else:
        raise ValueError("Unsupported LAMMPS potential style")
    if name.casefold() in {dest.casefold() for dest in files}:
        raise ValueError("Extra file would overwrite the staged potential")
    files[name] = potential
    staged[name] = spec["sha256"]
    commands = [*pair, f"timestep {dt / 1000:.17g}", "fix integrate all nve",
                f"dump td all custom {step} trajectory.dump id type x y z vx vy vz",
                "dump_modify td sort id format float %.17g time yes units yes",
                f"thermo {step}", f"run {n}"]
    return LAMMPSBackend(commands, command, files, staged, input_policy="managed",
                         before_read=before_read), staged


def _program_sha256(path):
    # System launchers can be symlinks or have hard-linked aliases.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_job(config_path, *, standalone=False):
    """Parse and fingerprint all inputs without executing or loading a potential."""
    path = Path(config_path).absolute()
    root = path.parent.resolve()
    config = read_json(path)
    times = _grid(config)
    if type(standalone) is not bool:
        raise ValueError("standalone must be a boolean selected by the caller")
    sources = {}
    if standalone:
        require_standalone()
        sources["runtime"] = "standalone"
    structure_path, sources["structure"] = _source(root, config["structure"])
    reference_path, sources["reference"] = _source(root, config["reference"])
    structure = read_state(structure_path)
    reference = read_state(reference_path)
    match_structure(structure, reference)
    sources["structure"]["atom_identity"] = structure.info["tde_identity"]
    sources["structure"]["composition"] = dict(Counter(structure.get_chemical_symbols()))
    sources["reference"]["atom_identity"] = reference.info["tde_identity"]
    directions = direction_orbits(structure, config["directions"],
                                  reduce_symmetry=config.get("reduce_symmetry", False),
                                  expand_equivalents=config.get("expand_equivalents", False),
                                  symprec=_number(config.get("symprec_A", 1e-5)))
    trials, sources["thermal_states"], temperatures = _trials(root, config, structure, directions)
    backend, staged = _backend(root, config, structure, sources, standalone=standalone)
    identity = {"config": config, "sources": sources, "commands": backend.commands,
                "directions": directions, "protocol": 1}
    return Job(config, structure, reference, directions, trials, backend, times, sources,
               fingerprint(identity), staged, root, temperatures)


def inspect_job(config_path, *, standalone=False):
    """Return the exact job binding used by run_job, without running the engine.

    A trusted site may use this value when authorizing a specific execution.
    This API reads metadata and hashes artifact bytes. It never imports an
    ML framework or deserializes a model.
    """
    job = prepare_job(config_path, standalone=standalone)
    return {"kind": "tde_preflight", "schema_version": 1, "input_sha256": job.input_sha256,
            "artifact_sha256": job.sources["potential"]["sha256"], "sources": job.sources,
            "config": job.config, "commands": job.backend.commands,
            "thermal_temperatures_K": job.thermal_temperatures_K,
            "cell_A": job.structure.cell.array.tolist(),
            "n_planned": len(job.trials), "sample_times_fs": list(job.times_fs)}
