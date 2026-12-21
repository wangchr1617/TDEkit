"""Read explicit single-frame states and fingerprint their physical content."""

import hashlib
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.io import read


def velocities_fs(atoms: Atoms) -> np.ndarray:
    """Cartesian Å/fs. Require explicit input even for a cold control."""
    velocities = atoms.info.get("velocities")
    if velocities is None:
        velocities = atoms.arrays.get("vel")
    if velocities is None and atoms.has("momenta"):
        velocities = atoms.get_velocities() * units.fs
    values = np.asarray(velocities, dtype=float)
    if values.shape != (len(atoms), 3) or not np.isfinite(values).all():
        raise ValueError("Thermal state requires finite explicit velocities in Å/fs")
    return values


def read_state(path, *, thermal=False) -> Atoms:
    frames = read(Path(path), index=":", format="extxyz")
    if len(frames) != 1:
        raise ValueError("Expected exactly one frame per structure, reference or thermal state")
    atoms = frames[0]
    # GPUMD writes mass (singular), ASE writes masses.
    if "mass" in atoms.arrays:
        if atoms.has("masses") and not np.array_equal(atoms.get_masses(), atoms.arrays["mass"]):
            raise ValueError("Conflicting mass columns")
        atoms.set_masses(atoms.arrays["mass"])
    if (not len(atoms) or np.any(atoms.numbers <= 0)
            or not np.isfinite(atoms.cell.array).all() or np.linalg.det(atoms.cell.array) <= 0
            or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.get_masses()).all()
            or np.any(atoms.get_masses() <= 0)):
        raise ValueError("Invalid species, positions, masses or cell")
    atoms.info["tde_identity"] = atom_identity(atoms)
    if thermal:
        atoms.info["velocities"] = velocities_fs(atoms).copy()
        if "group" in atoms.arrays:
            atoms.info["group"] = atoms.arrays["group"].copy()
    return atoms


def atom_identity(atoms):
    explicit = False
    for name, values in atoms.arrays.items():
        if name.casefold().replace("_", "") in {"id", "ids", "atomid", "atomids", "particleidentifier"}:
            if values.dtype.kind not in "iu" or not np.array_equal(values, np.arange(1, len(atoms) + 1)):
                raise ValueError("Explicit atom IDs must match the 1-based structure order")
            explicit = True
    return "explicit_id" if explicit else "input_order"


def match_structure(structure: Atoms, state: Atoms) -> None:
    """Reject incompatible identity maps and bases before staging any case."""
    atom_identity(structure)
    atom_identity(state)
    if (not np.array_equal(structure.numbers, state.numbers)
            or not np.array_equal(structure.pbc, state.pbc)
            or not np.allclose(structure.cell, state.cell, rtol=0, atol=2e-6)
            or not np.allclose(structure.get_masses(), state.get_masses(), rtol=0, atol=1e-6)):
        raise ValueError("Structure and state differ in atom identity, species, masses or cell")


def thermal_fingerprint(atoms: Atoms) -> str:
    """Ignore file comments, numeric spelling, metadata and periodic images."""
    coordinates = atoms.get_scaled_positions(wrap=False)
    coordinates = np.round(coordinates, 11)
    coordinates[:, atoms.pbc] %= 1.0
    digest = hashlib.sha256()
    for values in (atoms.numbers, atoms.pbc, np.round(atoms.cell.array, 10),
                   np.round(atoms.get_masses(), 8), coordinates, np.round(velocities_fs(atoms), 12)):
        data = np.asarray(values, dtype="<f8").copy()
        data[data == 0] = 0.0  # canonicalize signed zero
        digest.update(data.tobytes())
    return digest.hexdigest()
