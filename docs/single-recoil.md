# Single-recoil API

The single-recoil API gives GPUMD, LAMMPS, and CP2K one common interface for recoil events and trajectory checks. Each backend wraps the native engine runner and takes standard engine commands, leaving the potential, time step, integrator, and dump frequency up to you:

```python
from tdekit.core import read_restart
from tdekit.recoil import GPUMDBackend, RecoilEvent, run_recoil

atoms = read_restart("restart.xyz")
backend = GPUMDBackend(
    commands=[
        "potential nep.txt", "ensemble nve", "time_step 0",
        "dump_exyz 1 1 0", "run 1",
        "time_step 0.1", "dump_exyz 2 1 0", "run 2",
    ],
    nep_path="my_potential.txt",
)
result = run_recoil(
    atoms, RecoilEvent(atom_id=1, energy_ev=1.0, direction=[1, 0, 0]),
    backend, "runs/one_recoil", sample_times_fs=[0, 0.2],
)
for frame in result.frames:
    print(frame.time_fs, frame.atom_ids, frame.velocities_angstrom_fs)
```

Atom IDs are 1-based in ASE input order, and `direction` is normalized in Cartesian space before launching. The default `impulse` mode assigns the target energy to the velocity increment (so any pre-existing thermal velocity adds a cross term to the total kinetic-energy change, and a 0 eV impulse leaves the initial state untouched). The optional `replace` mode keeps the historical velocity-replacement and momentum-compensation behavior. Explicit `atoms.info["velocities"]` (in Å/fs) override ASE momenta.

The snippet above uses GPUMD 5.3 syntax; see [TDE jobs](tde-job.md) for GPUMD 5.9.1 commands. Every runner accepts either an executable path or a command prefix such as `["mpirun", "-np", "2", "/opt/lmp"]`, and stages extra files via `extra_files={"Si.sw": "potentials/Si.sw"}`. Pick a fresh destination directory without colliding with reserved input or receipt filenames. In `replace` mode, the receipt reports both the PKA's own kinetic-energy change and the whole system's change.

## Backend output requirements

| Backend | Output read by the unified interface |
| --- | --- |
| `GPUMDBackend` | `dump.xyz` containing `Time` (fs), positions, velocities, and potential energy. The verified GPUMD 5.3 example uses `dump_exyz` with a zero-time output stage. |
| `LAMMPSBackend` | `trajectory.dump` from `dump ... custom ... id type x y z vx vy vz` and `dump_modify ... time yes units yes` (`metal` units, reading time in ps). Rows are aligned by atom ID even if unsorted, and ASE maps restricted triclinic dumps back to the input Cartesian basis. |
| `CP2KBackend` | Fixed-cell Quickstep NVE/NVT deck including `tdekit-state.inc`, writing `<project>-pos-1.xyz`, `<project>-vel-1.xyz`, and `<project>-1.ener` (keep `project` matched to the output prefix, using default units and matching KIND masses). Position, velocity, and energy records are cross-checked. |

Because CP2K XYZ files omit the lattice, the backend reuses the input cell on every frame. CP2K and GPUMD identify atoms by species and output order (unlike LAMMPS's explicit IDs), so `atom_identity` records which convention was used (same-species permutations cannot be detected in order-only trajectories).

Before writing the `recoil.json` receipt, TDEkit verifies clean engine termination, finite cells/positions/velocities, matching species and periodicity, a strictly increasing clock aligned to `sample_times_fs`, and an exact frame at time zero. Default tolerances are `1e-5 fs` (time), `2e-6 Å` (positions modulo periodic images and cell), and `2e-7 Å/fs` (initial velocities). If a run fails checks, TDEkit raises an exception and leaves all raw files on disk for inspection.

Pass `--unified` to the small engine scripts to exercise this API directly:

```bash
python examples/lammps_recoil.py /path/to/lammps-check --unified
python examples/cp2k_recoil.py /path/to/cp2k-check --unified
python examples/gpumd_recoil.py /path/to/gpumd-check --unified
```

See the [GPUMD trajectory format](https://gpumd.org/gpumd/output_files/dump_xyz.html) and [CP2K velocity units](https://manual.cp2k.org/cp2k-2024_2-branch/CP2K_INPUT/MOTION/PRINT/VELOCITIES.html) for format details.
