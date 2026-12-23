# Development scope

TDEkit builds on ASE structures and keeps recoil protocols separate from engine-specific units and input syntax, storing each simulation in its own case directory. Validation starts with a zero-energy control and a known nonzero recoil, verifying atom identity, initial velocities, finite energies, and trajectory completeness for the tested engines and potentials.

| Reference project | Practice adopted in TDEkit's design |
| --- | --- |
| [GPUMD-Wizard](https://github.com/Jonsnow-willow/GPUMD-Wizard), AGPL-3.0 | Use ASE structures, keep worked examples separate from core code, and let users bring their own engine binary. |
| [ezcascades](https://github.com/mb4512/ezcascades), CC0-1.0 | Record explicit case parameters and separate threshold searches from multicascade workflows. |
| [irradiapy](https://github.com/acgc99/irradiapy), MIT | Record cascade provenance and keep post-processing independent of simulation execution. |

These projects inform workflow design only; TDEkit uses its own implementation under the MIT license.

## Development

See the [validation record](validation.md) for executed LAMMPS, CP2K, and GPUMD checks, and the [NEP–ZBL guide](nep-zbl.md) for fitting short-range repulsion amplitudes against a fixed NEP backbone. For production recoil studies, retain the pristine reference and actual initial state, document independent thermal repeats, and choose a converged time step and observation window for your material. Potentials and site scheduler configs remain user inputs.
