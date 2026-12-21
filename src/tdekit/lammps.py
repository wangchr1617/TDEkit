"""Input and execution for atomic LAMMPS cases in metal units."""

import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
from ase import Atoms, units
from ase.io import write
from ase.calculators.lammps import Prism

from ._execution import Command, ExtraFiles, PathLike, resolve_command, stage_files, validate_extra_files
from .core import resolve_executable as resolve_executable, write_run


def _lammps_basis(atoms):
    """Return the integer row operations shortening periodic tilt factors."""
    prism = Prism(atoms.cell.array, pbc=atoms.pbc)
    if np.array_equal(prism.lammps_cell, prism.lammps_tilt):
        return None
    # ASE already computes a reduced periodic basis. Apply its unimodular
    # translation only to the cell. Prism(reduce_cell=True) would also wrap
    # Cartesian velocity vectors as positions, changing the recoil energy.
    transform = np.linalg.solve(prism.lammps_tilt.T, prism.lammps_cell.T).T
    basis = np.rint(transform).astype(int)
    if (not np.allclose(transform, basis, atol=1e-9, rtol=0)
            or round(np.linalg.det(basis)) != 1):
        raise ValueError("Cannot reduce the LAMMPS box without changing its periodic lattice")
    return basis


def run_lammps(
    atoms: Atoms,
    dirname: PathLike,
    commands: Iterable[str],
    *,
    executable: Command = "lmp",
    extra_files: ExtraFiles = None,
    input_policy: str = "managed",
    expected_sha256=None,
    before_read: Iterable[str] = (),
) -> None:
    """Write an ASE structure and run commands after reading the data file.

    Cartesian velocities in atoms.info["velocities"] (Å/fs), if present,
    take precedence over ASE momenta. LAMMPS atom IDs start at one and
    follow the ASE atom order. Element types follow alphabetical order.
    Use before_read for initialization settings needed before read_data.
    """
    engine = resolve_command(executable)
    files = validate_extra_files(extra_files, input_policy=input_policy)
    if not len(atoms) or atoms.cell.rank != 3:
        raise ValueError("LAMMPS requires atoms and a three-dimensional cell")

    model = atoms.copy()
    basis = _lammps_basis(model)
    if basis is not None:
        model.set_cell(basis @ atoms.cell.array, scale_atoms=False, apply_constraint=False)
        model.wrap()
    atomic_masses = model.get_masses()
    if "velocities" in atoms.info:
        velocities = np.asarray(atoms.info["velocities"], dtype=float)
        if velocities.shape != (len(atoms), 3) or not np.isfinite(velocities).all():
            raise ValueError("Expected finite velocities with shape (n_atoms, 3)")
        model.set_momenta(velocities * atomic_masses[:, None] / units.fs, apply_constraint=False)

    if not np.isfinite(atomic_masses).all() or np.any(atomic_masses <= 0):
        raise ValueError("LAMMPS requires positive finite masses")
    for symbol in set(model.get_chemical_symbols()):
        masses = atomic_masses[model.symbols == symbol]
        if not np.all(masses == masses[0]):
            raise ValueError(f"LAMMPS atomic style requires one mass per type: {symbol}")

    directory = Path(dirname)
    directory.mkdir(parents=True, exist_ok=False)
    stage_files(directory, files, expected_sha256=expected_sha256)
    write(directory / "model.data", model, format="lammps-data", units="metal",
          atom_style="atomic", masses=True, velocities=model.has("momenta"),
          force_skew=True)
    boundary = " ".join("p" if periodic else "f" for periodic in model.pbc)
    write_run(["units metal", "atom_style atomic", f"boundary {boundary}",
               *before_read, "read_data model.data", *commands], directory / "in.lammps")
    with (directory / "lammps.out").open("w", encoding="utf-8") as log:
        subprocess.run([*engine, "-in", "in.lammps"], cwd=directory, stdout=log,
                       stderr=subprocess.STDOUT, shell=False, check=True)
